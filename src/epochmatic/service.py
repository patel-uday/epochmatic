from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from filelock import FileLock, Timeout

from . import config as settings
from .db import Store
from .estimate import forecast
from .intake import inspect_source, stage
from .planner import plan
from .scheduling import validate_options
from .providers import adapter
from .quota import snapshots
from .storage import adopt_checkpoint, backup, checkpoint_step
from .util import atomic_json, now, read_json


def submit(
    source: str,
    *,
    provider="auto",
    gpu="auto",
    includes=(),
    args=(),
    segment_seconds=39600,
    non_resumable=False,
    chain=(),
    estimated_seconds=None,
    provider_estimates=None,
    _enqueue=True,
) -> str:
    validate_options(provider, chain, estimated_seconds, provider_estimates)
    if chain and non_resumable:
        raise ValueError("A provider chain requires checkpoint/resume integration")
    path = Path(source).resolve()
    inspection = inspect_source(path)
    if not inspection["portable"] and not non_resumable:
        raise ValueError(
            "No SDK checkpoint integration detected. Add epochmatic.sdk.Session or epochmatic.hf.integrate(); "
            "use --non-resumable only for a one-segment job with no automatic retry."
        )
    if not 1 <= segment_seconds <= 39600:
        raise ValueError("Segment duration must be between 1 and 39600 seconds")
    spec = {
        "entry": path.name,
        "provider": provider,
        "gpu": gpu,
        "args": list(args),
        "segment_seconds": segment_seconds,
        "portable": not non_resumable,
        "min_segment_seconds": min(5, segment_seconds),
        "chain": list(chain),
        "estimated_seconds": estimated_seconds,
        "provider_estimates": dict(provider_estimates or {}),
    }
    store = Store()
    jid = store.create(spec, state="staging")
    root = settings.job_dir(jid)
    try:
        manifest = stage(path, root / "code", [Path(p) for p in includes])
        code_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        atomic_json(root / "manifest.json", manifest)
        store.update(jid, "queued" if _enqueue else "staging", code_id=code_id, inspection=inspection)
        store.event(jid, "submitted", "Inputs snapshotted; job queued")
    except BaseException:
        store.update(jid, "failed", reason="Input staging failed; nothing was launched")
        raise
    return jid


def submit_many(requests: list[dict]) -> list[str]:
    """Stage a bounded independent batch before making any member runnable."""
    if not 1 <= len(requests) <= 32:
        raise ValueError("Submit between 1 and 32 independent jobs")
    ids = []
    store = Store()
    try:
        for request in requests:
            options = dict(request)
            source = options.pop("path")
            if any(k.startswith("_") for k in options):
                raise ValueError("Private submission options are not accepted")
            ids.append(submit(source, **options, _enqueue=False))
        with store.conn:
            for jid in ids:
                store.conn.execute(
                    "UPDATE jobs SET state='queued',updated=? WHERE id=? AND state='staging'", (now(), jid)
                )
    except Exception:
        for jid in ids:
            store.update(jid, "failed", reason="Batch staging aborted; no batch jobs launched")
        raise
    return ids


def progress(path: Path) -> list[dict]:
    if not path.exists():
        return []
    result = []
    # Tolerate a partial final line while a worker is writing.
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[-300:]:
        try:
            event = json.loads(line)
            if isinstance(event, dict):
                result.append(event)
        except ValueError:
            continue
    return result


def status(jid: str) -> dict:
    store = Store()
    job = store.job(jid)
    segments = store.segments(jid)
    events = []
    if segments:
        events = progress(settings.job_dir(jid) / "segments" / segments[-1]["id"] / "progress.jsonl")
    job["progress"] = events[-1] if events else None
    job["forecast"] = forecast(events)
    if job["state"] not in {"running", "collecting"}:
        job["forecast"] = {"state": job["state"], "note": "No active completion forecast in this state"}
    job["segments"] = segments
    return job


class Controller:
    def __init__(self):
        self.store = Store()
        self.config = settings.load()
        self.quotas = []
        self.last_quota = 0.0

    def tick(self):
        self.config = settings.load()
        # Reconcile/collect existing work before slow quota calls or new allocations.
        for segment in self.store.segments(active=True):
            try:
                self.reconcile(segment)
            except Exception as exc:
                self.store.segment_update(segment["id"], error_type=type(exc).__name__)
                self.store.update(
                    segment["job_id"], reason="Provider reconciliation unavailable; reservation retained"
                )
        if time.monotonic() - self.last_quota > 120 or not self.quotas:
            self.quotas = snapshots(self.config, self.store)
            self.last_quota = time.monotonic()
        for job in self.store.jobs():
            if job["state"] in {"queued", "waiting_quota"}:
                self.launch(job)

    def launch(self, job):
        if any(s["job_id"] == job["id"] for s in self.store.segments(active=True)):
            return
        spec = {**job["spec"], "job_id": job["id"]}
        history = self.store.segments(job["id"])
        estimates = dict(spec.get("provider_estimates", {}))
        fraction = 1.0
        committed = checkpoint_step(settings.job_dir(job["id"]) / "checkpoints", job["detail"]["code_id"])
        for previous in history:
            events = progress(settings.job_dir(job["id"]) / "segments" / previous["id"] / "progress.jsonl")
            measured = forecast(events)
            if events and events[-1].get("total", 0) > 0:
                total = events[-1]["total"]
                fraction = max(1e-9, (total - committed) / total)
                if measured["state"] == "estimated":
                    estimates[previous["provider"]] = measured["seconds_per_step"] * total
        spec["provider_estimates"] = {p: value * fraction for p, value in estimates.items()}
        if spec.get("estimated_seconds"):
            spec["estimated_seconds"] *= fraction
        decision = plan(spec, self.config, self.quotas, self.store.segments())
        selected = decision["selected"]
        self.store.update(job["id"], scheduling=decision)
        if not selected:
            self.store.update(
                job["id"], "waiting_quota", reason="No eligible allocation; controller will recheck"
            )
            return
        sid = self.store.reserve(
            job["id"],
            selected["provider"],
            selected["reservation"],
            selected["capacity"],
            selected["slots"],
            selected,
        )
        if sid is None:
            return
        root = settings.job_dir(job["id"])
        segment_root = root / "segments" / sid
        segment_root.mkdir(parents=True)
        shutil.copytree(root / "code", segment_root / "code")
        if (root / "checkpoints").exists():
            shutil.copytree(root / "checkpoints", segment_root / "checkpoints")
        atomic_json(
            segment_root / "spec.json",
            {
                **job["spec"],
                "segment": sid,
                "code_id": job["detail"]["code_id"],
                "seconds": selected["seconds"],
                "expected_step": checkpoint_step(root / "checkpoints", job["detail"]["code_id"]),
                "require_gpu": selected["gpu"] != "cpu",
                "grace_seconds": 30,
            },
        )
        self.store.update(
            job["id"],
            "running",
            provider=selected["provider"],
            gpu=selected["gpu"],
            reason="Launching segment",
        )
        self.store.event(job["id"], "launch", f"Starting {selected['provider']} / {selected['gpu']}")
        try:
            handle = adapter(selected["provider"]).submit(
                segment_root, self.config["providers"][selected["provider"]], selected["gpu"]
            )
            atomic_json(segment_root / "handle.json", handle)
            self.store.segment_update(sid, "running", handle=handle)
        except Exception as exc:
            # Never assume a timeout means the remote launch failed.
            self.store.segment_update(sid, "uncertain", error_type=type(exc).__name__)
            self.store.update(
                job["id"],
                "needs_attention",
                reason=(
                    "Launch outcome uncertain. Check provider session using intent.json, then epochmatic reconcile. "
                    "No automatic duplicate launch will occur."
                ),
            )
            self.store.event(job["id"], "attention", "Launch outcome uncertain; reservation retained")

    def reconcile(self, segment):
        jid, sid = segment["job_id"], segment["id"]
        root = settings.job_dir(jid)
        segment_root = root / "segments" / sid
        job = self.store.job(jid)
        handle = segment["handle"] or read_json(segment_root / "handle.json", {})
        if not handle:
            self.store.segment_update(sid, "uncertain")
            self.store.update(
                jid, "needs_attention", reason="Missing launch handle; reconcile before retrying"
            )
            return
        backend = adapter(segment["provider"])
        state = backend.poll(segment_root, handle)
        if state == "running":
            backend.progress(segment_root, handle)
            source = segment_root / "checkpoints" if segment["provider"] == "local" else None
            if (
                hasattr(backend, "checkpoint")
                and time.time() - segment["detail"].get("snapshot_at", 0) >= 120
            ):
                source = backend.checkpoint(segment_root, handle)
                self.store.segment_update(sid, snapshot_at=time.time())
            if source is not None:
                step = adopt_checkpoint(source, root / "checkpoints", job["detail"]["code_id"])
                if step is not None and step != job["detail"].get("checkpoint_step"):
                    self.store.update(jid, checkpoint_step=step)
                    backup(root, self.config)
            if job["state"] in {"pause_requested", "cancel_requested"} and not segment["detail"].get(
                "stop_sent"
            ):
                try:
                    backend.stop(segment_root, handle)
                    self.store.segment_update(sid, stop_sent=True)
                except RuntimeError:
                    self.store.update(
                        jid, reason="Cancel this Kaggle version in the provider UI; waiting for termination"
                    )
            return
        if state == "lost":
            self.store.segment_update(sid, "lost")
            self.store.event(jid, "lost", "Worker ended without a final artifact record")
            self._interrupted(job, root, None)
            return
        self.store.segment_update(sid, "collecting")
        collected = backend.collect(segment_root, handle)
        result = read_json(collected / "result.json")
        if not result or result.get("segment") != sid:
            raise ValueError("Missing or mismatched segment completion record")
        step = adopt_checkpoint(collected / "checkpoints", root / "checkpoints", job["detail"]["code_id"])
        if (collected / "outputs").exists():
            shutil.copytree(collected / "outputs", root / "outputs", dirs_exist_ok=True)
        if collected != segment_root and (collected / "progress.jsonl").exists():
            shutil.copy2(collected / "progress.jsonl", segment_root / "progress.jsonl")
        # Cloud termination is confirmed by collect before releasing reservation.
        self.store.segment_update(
            sid, "finished", elapsed=result.get("elapsed", 0), finished_at=time.time(), result=result
        )
        self.store.update(jid, checkpoint_step=step)
        self.store.event(jid, "segment_end", f"Segment {result['state']}; committed step {step}")
        try:
            backup(root, self.config)
        except Exception:
            self.store.update(
                jid,
                "needs_attention",
                reason="Local artifacts saved; Drive backup failed. Fix storage then resume.",
            )
            return
        if job["state"] == "cancel_requested":
            self.store.update(jid, "cancelled")
        elif job["state"] == "pause_requested":
            self.store.update(jid, "paused")
        elif result["state"] == "complete":
            atomic_json(root / "complete.json", {"job": jid, "segment": sid, "at": now()})
            self.store.update(jid, "complete", reason="Process succeeded and artifacts were collected")
        else:
            self._interrupted(job, root, result)

    def _interrupted(self, job, root, result):
        if job["state"] in {"cancel_requested", "pause_requested"}:
            self.store.update(job["id"], "cancelled" if job["state"] == "cancel_requested" else "paused")
            return
        if result and result["state"] == "failed":
            self.store.update(
                job["id"], "failed", reason="Training process failed; inspect logs before retrying"
            )
            return
        step = checkpoint_step(root / "checkpoints", job["detail"]["code_id"])
        previous = job["detail"].get("resume_step", -1)
        stalls = job["detail"].get("stalls", 0) + 1 if step <= previous else 0
        if not job["spec"]["portable"] or step == 0 or stalls >= self.config["max_failures"]:
            self.store.update(
                job["id"],
                "needs_attention",
                reason="No usable advancing checkpoint; automatic restart stopped",
            )
        else:
            self.store.update(
                job["id"],
                "queued",
                resume_step=step,
                stalls=stalls,
                reason="Checkpoint ready for next segment",
            )


def control(jid: str, action: str):
    store = Store()
    job = store.job(jid)
    active = any(s["job_id"] == jid for s in store.segments(active=True))
    if action == "resume":
        if active:
            raise ValueError("An active/uncertain segment still exists; reconcile it first")
        if job["state"] in {"complete", "cancelled"}:
            raise ValueError("Terminal job cannot be resumed; submit a new job")
        state = "queued"
    else:
        if job["state"] in {"complete", "cancelled"}:
            raise ValueError("Job is already terminal")
        state = (
            ("pause_requested" if action == "pause" else "cancel_requested")
            if active
            else ("paused" if action == "pause" else "cancelled")
        )
    store.update(jid, state)
    store.event(jid, action, state)


def daemon(once=False):
    try:
        with FileLock(settings.home() / "controller.lock", timeout=0):
            controller = Controller()
            atomic_json(settings.home() / "controller.json", {"pid": os.getpid(), "started": now()})
            while True:
                atomic_json(settings.home() / "heartbeat.json", {"at": time.time(), "pid": os.getpid()})
                controller.tick()
                if once:
                    break
                time.sleep(controller.config["poll_seconds"])
    except Timeout:
        raise ValueError("A controller already owns this Epochmatic home") from None


def ensure_daemon():
    heartbeat = read_json(settings.home() / "heartbeat.json", {})
    if time.time() - heartbeat.get("at", 0) < 90:
        return
    log = (settings.home() / "controller.log").open("a", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).parent.parent) + os.pathsep + env.get("PYTHONPATH", "")
    try:
        subprocess.Popen(
            [sys.executable, "-m", "epochmatic", "controller"],
            stdout=log,
            stderr=log,
            env=env,
            start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    finally:
        log.close()
